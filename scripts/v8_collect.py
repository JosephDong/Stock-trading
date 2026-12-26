"""Collect a separate retrospective intraday-only CLS supplement. No price queries."""
from __future__ import annotations

import argparse
import hashlib
import heapq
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
from scripts.v5_collect import CONFIG, _hashes, _page

from scripts.v6_collect import (FIRST, LAST, PAGE_SIZE, SNAPSHOTS, SPLITS, _reference,
                                _split, _screen, _counts, _check_hashes)
from scripts import v6_collect as v6


RAW = ROOT / 'data/raw/v8_bulletins'
BATCH = ROOT / 'data/batches/v8_intraday'
PLAN = BATCH / 'schedule.json'
EXPOSURE = BATCH / 'prior_exposure.json'
OLD_BATCHES = v6.OLD_BATCHES + ('v6_extra',)
OLD_RAW = v6.OLD_RAW + ('v6_bulletins',)
SEED = 'A8-intraday-v1'
MORNING = ('09:55:00', '10:15:00', '10:35:00', '11:05:00', '11:20:00')
AFTERNOON = ('13:30:00', '13:55:00', '14:20:00', '14:35:00')
LAG = timedelta(minutes=90)


def _failure(_, **details):
    log_event(RAW / 'failures.jsonl', **details)


def _clocks(days, anchors, session):
    result = {}
    for start in range(0, len(days), len(anchors)):
        block = days[start:start+len(anchors)]
        def rank(day):
            return hashlib.sha256(f'{SEED}|{session}|{day}'.encode('ascii')).digest()
        result.update(zip(sorted(block, key=rank), anchors))
    return result


def schedule(days):
    if days != sorted(set(days)):
        raise ValueError('Expected unique increasing trading days')
    am, pm = _clocks(days, MORNING, 'am'), _clocks(days, AFTERNOON, 'pm')
    return [parse_time(d + 'T' + clocks[d]).isoformat() for d in days for clocks in (am, pm)]


def _path(moment):
    return RAW / ('%d_%d.json' % (int(parse_time(moment).timestamp()), PAGE_SIZE))


def _freeze(days, sources):
    original = read_json(v6.PLAN)['plan']
    if days != original['sessions'] or len(days) != 704 or original['snapshots'] != list(SNAPSHOTS):
        raise ValueError('Unexpected V6 reference data')
    times = schedule(days)
    old = {p.name for name in OLD_RAW for p in (ROOT / 'data/raw' / name).glob('*.json')}
    if any(_path(t).name in old for t in times):
        raise ValueError('Existing CLS page collision')
    plan = dict(first=FIRST, last=LAST, page_size=PAGE_SIZE, sessions=days, schedule=times,
                seed=SEED, morning=list(MORNING), afternoon=list(AFTERNOON),
                assignment='Rank SHA-256 of seed|am or pm|ISO date within consecutive 5 or 4 day blocks',
                probe=[times[0], times[len(times)//2+1], times[-1]], snapshots=list(SNAPSHOTS),
                publication_clock=['09:30:00', '14:50:00'], maximum_anchor_lag_minutes=90,
                split_end_exclusive=original['split_end_exclusive'],
                inputs=_hashes(sources + [CONFIG, v6.PLAN, EXPOSURE]))
    if PLAN.exists():
        if read_json(PLAN)['plan'] != plan:
            raise ValueError('Refusing to alter frozen acquisition plan')
    else:
        write_json(PLAN, dict(frozen_at=datetime.now(CHINA).isoformat(), plan=plan))
    return plan


def _prior():
    # The usage log is append-only across experiments. Preserve the exact exclusion
    # set for this one, without depending on later registration of V8 events.
    if not EXPOSURE.exists():
        stores = [ROOT / 'data/used/usage.sqlite', ROOT / 'data/screened/news.sqlite']
        original = _hashes(stores)
        exposure = {k: sorted(v) for k, v in prior_exposure().items()}
        if original != _hashes(stores):
            raise ValueError('Exposure store changed during export')
        write_json(EXPOSURE, dict(exported_at=datetime.now(CHINA).isoformat(),
                                  source_at_export=original, exposure=exposure))
    return read_json(EXPOSURE)['exposure']


def _timing(item, anchor, config):
    at = parse_time(item['ctime'])
    if at.date() != anchor.date() or not '09:30:00' <= at.strftime('%H:%M:%S') <= '14:50:00':
        return 'outside_intraday'
    reason = v6._timing(item, anchor, config)
    if reason is None and anchor > at + LAG:
        return 'stale_at_anchor'
    return reason


def _fetch(moment, base):
    when = parse_time(moment)
    if not _path(moment).exists():
        news.fetch_page(int(when.timestamp()), PAGE_SIZE, base, cache_dir=RAW)
    return _page(read_json(_path(moment)), when, PAGE_SIZE)


def _plan():
    original = read_json(v6.PLAN)['plan']
    _check_hashes(original['inputs'])
    with patch.object(market, 'log_event', _failure):
        days, universe, sources = _reference()
    _prior()
    return _freeze(days, sources), universe


def collect(probe_only=False):
    plan, universe = _plan()
    base = read_json(CONFIG)
    with patch.object(news, 'log_event', _failure):
        for moment in plan['probe']:
            items = _fetch(moment, base)
            valid = sum(_timing(r, parse_time(moment), base) is None for r in items)
            if not valid:
                raise ValueError('No timely records on probe page ' + moment)
            print('probe', moment, 'page', len(items), 'timely', valid, flush=True)
        if not probe_only:
            for i, moment in enumerate(plan['schedule'], 1):
                if moment not in plan['probe']:
                    _fetch(moment, base)
                if i % 100 == 0 or i == len(plan['schedule']):
                    print('CLS pages', i, '/', len(plan['schedule']), flush=True)
    return plan, universe


def _archive(base, inputs):
    """Exact exclusion spans all prior archives. Similarity uses past observations only."""
    ids, hashes = set(), set()
    for prior in (_prior(), read_json(v6.EXPOSURE)['exposure']):
        ids.update(prior['used_ids'], prior['screened_ids'])
        hashes.update(prior['used_hashes'], prior['screened_hashes'])
    legacy = sorted((ROOT / 'data').glob('news*.json')) + sorted((ROOT / 'data/snapshots').glob('news*.json'))
    batches = [BATCH.parent / s for s in OLD_BATCHES]
    pages = sorted((p for folder in OLD_RAW for p in (ROOT / 'data/raw' / folder).glob('*.json')),
                   key=lambda p: (p.name, p.parent.name))
    inputs.update(_hashes([EXPOSURE, v6.EXPOSURE] + legacy + pages + [
        folder / filename for folder in batches for filename in ('manifest.json', 'news.jsonl')]))
    for source in batches + legacy:
        for r in load_news(source) if source.is_dir() else read_json(source)['news']:
            ids.add(str(r['id']))
            hashes.add(r['content_hash'])
    # Old reports keep the V6 180-minute cutoff and revision checks. Only the
    # first verified old observation can enter the historical similarity index.
    history = {}
    for path in pages:
        anchor = parse_time(int(path.stem.split('_')[0]))
        for item in read_json(path)['response']['data']['roll_data']:
            row = news.normalize(item, base)
            uid = row['id']
            ids.add(uid)
            hashes.add(row['content_hash'])
            if uid not in history and row['content'] and v6._timing(item, anchor, base) is None:
                history[uid] = (anchor, row)
    return ids, hashes, sorted(history.values(), key=lambda pair: (pair[0], pair[1]['id']))


class _Observed(_Recent):
    """Query the V4 similarity index, deferring insertion until page availability."""

    def compare(self, row):
        # V4 combines lookup and insert. Keep its expiry of old postings but
        # retract the query row so it cannot affect an earlier observation.
        if row['id'] in self.by_id:
            raise ValueError('Duplicate item in the historical index')
        group, score = self.observe(row)
        _, key = self.records.pop()
        title, body, *_ = self.by_id.pop(key)
        for gram in title | body:
            self.postings[gram].remove(key)
            if not self.postings[gram]:
                del self.postings[gram]
        return group, score


def _build_rows(pages, universe, base, archive):
    prior_ids, prior_hashes, history = archive
    index, observed = SnapshotIndex(universe), _Observed()
    ids, hashes, events, audit, sources = {}, {}, [], [], []
    # At equal timestamps evaluate publications before admitting a page into
    # the historical index. Old and V8 pages therefore obey the same rule.
    queue = [(parse_time(item['ctime']), 0, str(item['id']), anchor, i, item)
             for anchor, page in pages for i, item in enumerate(page)]
    queue.extend((seen, 1, past['id'], seen, -1, past) for seen, past in history)
    heapq.heapify(queue)
    page_clock, local = None, None
    while queue:
        at, available, uid, anchor, i, item = heapq.heappop(queue)
        if available:
            observed.observe(dict(item, issuer_matches=index.matches(item), published_at=at.isoformat()))
            continue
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
                if page_clock != anchor:
                    # The morning and afternoon acceptance windows do not overlap.
                    if page_clock and page_clock > anchor:
                        raise ValueError('Unexpected page order')
                    page_clock, local = anchor, _Recent()
                row['issuer_matches'] = index.matches(row)
                group, similarity = observed.compare(row)
                # Within each page, discard retellings without treating the
                # other page contents as observable prior news for a score.
                within_page, _ = local.observe(row)
                if group == uid and within_page != uid:
                    group = ids[within_page]
                ids[uid] = hashes[h] = group
                heapq.heappush(queue, (anchor, 1, uid, anchor, i, row))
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


def _lines(name):
    with (BATCH / (name + '.jsonl')).open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def _save(name, records):
    path = BATCH / (name + '.jsonl')
    if path.exists():
        if _lines(name) != records:
            raise ValueError('Existing V8 output differs: ' + name)
    else:
        temp = path.with_suffix('.' + str(time.time_ns()) + '.tmp')
        _write_lines(temp, records)
        temp.rename(path)
    return sha(path)


def _check(events, audit, sources, screening, plan, base):
    if not events or not len(events) == len(sources) == len(screening):
        raise ValueError('Incomplete V8 news batch')
    if (len({r['id'] for r in events}) != len(events)
            or len({r['content_hash'] for r in events}) != len(events)):
        raise ValueError('Duplicate V8 news')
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
                or at.date() != anchor.date() or not '09:30:00' <= at.strftime('%H:%M:%S') <= '14:50:00'
                or bool(decision['codes']) != decision['eligible']
                or not r['split'] == decision['split'] == _split(at)
                or not r['historical_text_safe'] or r['prior_status'] != 'unseen'
                or not at <= edit <= anchor <= at + LAG
                or edit > at + timedelta(minutes=base['processing_minutes'])
                or any(parse_time(i['known_from']) > at for i in r['issuer_matches'])
                or (last and at < last)):
            raise ValueError('V8 provenance, split or timing violation')
        last = at


def _verify_pages(events, audit, sources, plan, base):
    """Tie both retained records and exclusions to the scheduled source positions."""
    positions = {(s['anchor'], s['index']): (s['id'], row) for row, s in zip(events, sources)}
    positions.update({(s['anchor'], s['index']): (s['id'], None) for s in audit})
    raw_ids = set()
    for moment in plan['schedule']:
        anchor = parse_time(moment)
        page = _page(read_json(_path(moment)), anchor, PAGE_SIZE)
        for i, item in enumerate(page):
            uid, row = positions[moment, i]
            if str(item['id']) != uid:
                raise ValueError('Source ID mismatch')
            raw_ids.add(uid)
            if row is not None:
                if (_timing(item, anchor, base) is not None or
                        any(row[k] != v for k, v in news.normalize(item, base).items())):
                    raise ValueError('V8 retained text differs from the scheduled page')
    return len(raw_ids)


def verify():
    manifest = read_json(BATCH / 'manifest.json')
    _check_hashes(manifest['inputs'])
    _check_hashes(manifest['source_sha256'])
    plan = read_json(PLAN)['plan']
    events = load_news(BATCH)
    for name in ('exclusions', 'provenance', 'screening'):
        if sha(BATCH / (name + '.jsonl')) != manifest[name + '_sha256']:
            raise ValueError('Altered V8 ' + name)
    audit, sources, screening = map(_lines, ('exclusions', 'provenance', 'screening'))
    base = read_json(CONFIG)
    _check(events, audit, sources, screening, plan, base)
    raw_ids = _verify_pages(events, audit, sources, plan, base)
    counts = _counts(events, audit, screening)
    if (any(manifest[k] != v for k, v in counts.items()) or manifest['raw'] != len(events) + len(audit)
            or manifest['raw_ids'] != raw_ids or manifest['pages'] != 2 * len(plan['sessions'])
            or plan['sessions'] != read_json(v6.PLAN)['plan']['sessions']
            or plan['schedule'] != schedule(plan['sessions']) or manifest['schedule'] != plan['schedule']):
        raise ValueError('V8 manifest mismatch')
    return counts


def prepare(cached_only=False):
    if (BATCH / 'manifest.json').exists():
        return verify()
    started = time.monotonic()
    plan, universe = _plan() if cached_only else collect()
    paths = [_path(t) for t in plan['schedule']]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError('Incomplete V8 cache')
    base, inputs = read_json(CONFIG), dict(plan['inputs'])
    print('Indexing previously sampled CLS reports', flush=True)
    archive = _archive(base, inputs)
    inputs.update(_hashes([PLAN] + paths))
    pages = [(parse_time(t), _page(read_json(_path(t)), parse_time(t), PAGE_SIZE)) for t in plan['schedule']]
    print('Deduplicating, archive IDs', len(archive[0]), flush=True)
    events, audit, sources = _build_rows(pages, universe, base, archive)
    if any(r['id'] in archive[0] or r['content_hash'] in archive[1] for r in events):
        raise ValueError('Contamination from pre-existing news')
    print('Mapping', len(events), 'retained articles', flush=True)
    screening = _screen(events, base, inputs)
    _check(events, audit, sources, screening, plan, base)
    _check_hashes(inputs)
    code = [Path(__file__).resolve(), ROOT / 'scripts/v5_collect.py', ROOT / 'scripts/v6_collect.py'] + [
        ROOT / 'src/ashare_event' / (m + '.py') for m in
        ('v4_news', 'v4_data', 'strategy_a_v2', 'news', 'market', 'common')]
    outputs = {name + '_sha256': _save(name, rows) for name, rows in [
        ('news', events), ('exclusions', audit), ('provenance', sources), ('screening', screening)]}
    ages = [(parse_time(s['anchor']) - parse_time(e['published_at'])).total_seconds()
            for s, e in zip(sources, events)]
    manifest = dict(
        status='complete', completed=datetime.now(CHINA).isoformat(), first=FIRST, last=LAST,
        sessions=len(plan['sessions']), schedule=plan['schedule'], pages=len(pages), page_size=PAGE_SIZE,
        raw=len(pages) * PAGE_SIZE, raw_ids=len({str(i['id']) for _, page in pages for i in page}),
        source='财联社历史电报，交易日上午、下午各抽一页，保留同日 09:30 至 14:50 且不超过 90 分钟的稿件，含午休。'
               '最后一个可选采样时间为 14:35，之后发布的稿件无法进入本批。',
        earliest_lag_seconds=min(ages), latest_lag_seconds=max(ages),
        by_anchor_clock=dict(Counter(r['anchor'][11:16] for r in sources)),
        caveat='同一历史区间内的补充样本，已排除旧稿及重复正文。覆盖率未知，样本受新闻密度、时段、'
               '旧样本覆盖和修订状态影响，可能存在事后回填。各时间段沿用研究分组，均不构成独立未来盲测。',
        processing_minutes=base['processing_minutes'], maximum_anchor_lag_minutes=LAG.total_seconds()/60,
        revision_rule='Require published <= modified <= min(page cutoff, published + processing time)',
        issuer_source='BaoStock query_all_stock, full replacement from next midnight, no tradeStatus filter',
        issuer_snapshots=list(SNAPSHOTS), issuer_counts=dict(Counter(r['known_from'] for r in universe)),
        archive_ids=len(archive[0]), archive_hashes=len(archive[1]), archive_history=len(archive[2]),
        dedup_window_days=WINDOW.days, split_end_exclusive=plan['split_end_exclusive'],
        dedup='Exclude exact ID or text hash from any earlier archive, including excluded rows. '
              'Available old reports and V8 pages enter similarity history strictly before publication. '
              'Within-page comparison by publication and ID is only for duplicate exclusion.',
        prior_maximum_anchor_lag_minutes=v6.LAG.total_seconds()/60,
        screening='map_event with V3 feature_config and dated edges. Eligible excludes V3-only candidates.',
        command='python -m scripts.v8_collect', python=sys.version,
        inputs=inputs, source_sha256=_hashes(code), build_seconds=time.monotonic() - started,
        **_counts(events, audit, screening), **outputs)
    write_json(BATCH / 'manifest.json', manifest)
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--probe', action='store_true')
    mode.add_argument('--collect-only', action='store_true')
    mode.add_argument('--cached-only', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.probe or args.collect_only:
        collect(probe_only=args.probe)
    else:
        print(verify() if args.verify else prepare(cached_only=args.cached_only))
