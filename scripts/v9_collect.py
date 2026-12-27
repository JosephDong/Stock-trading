"""Register, fetch and audit a separate retrospective CLS intraday supplement."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timedelta

from ashare_event import news
from ashare_event.common import CHINA, ROOT, parse_time, read_json, write_json
from ashare_event.v4_data import V3
from ashare_event.v4_news import (WINDOW, SnapshotIndex, _Recent, _write_lines, load_news,
                                  prior_exposure, sha)
from scripts import v6_collect as v6, v8_collect as v8
from scripts.v5_collect import CONFIG, PREFIX, _hashes, _page
from scripts.v6_collect import FIRST, LAST, PAGE_SIZE, SNAPSHOTS, _check_hashes, _counts, _split


RAW = ROOT / 'data/raw/v9_bulletins'
BATCH = ROOT / 'data/batches/v9_intraday'
PLAN = BATCH / 'schedule.json'
EXPOSURE = BATCH / 'prior_exposure.json'
MANIFEST = BATCH / 'manifest.json'
OLD_RAW = v8.OLD_RAW + ('v8_bulletins',)
OLD_BATCHES = v8.OLD_BATCHES + ('v8_intraday',)
ANCHORS = ('09:59:59', '11:30:00', '13:19:59', '14:50:00')
MIN_PAUSE_SECONDS = 1.0


def schedule(days, skipped=()):
    if days != sorted(set(days)):
        raise ValueError('Expected unique increasing trading days')
    skip = set(skipped)
    return [t for d in days for clock in ANCHORS
            if (t := parse_time(d + 'T' + clock).isoformat()) not in skip]


def _path(moment):
    return RAW / ('%d_%d.json' % (int(parse_time(moment).timestamp()), PAGE_SIZE))


def _read_page(moment):
    return _page(read_json(_path(moment)), parse_time(moment), PAGE_SIZE)


def _archives():
    legacy = sorted((ROOT / 'data').glob('news*.json')) + sorted((ROOT / 'data/snapshots').glob('news*.json'))
    batches = [BATCH.parent / name for name in OLD_BATCHES]
    pages = []
    for folder in OLD_RAW:
        files = list((ROOT / 'data/raw' / folder).glob('*.json'))
        if not files:
            raise FileNotFoundError('Missing prior CLS cache ' + folder)
        pages.extend(files)
    pages.sort(key=lambda p: (int(p.stem.split('_')[0]), p.as_posix()))
    return legacy, batches, pages


def _freeze_exposure():
    # Never refresh the exclusion snapshot after this batch has entered the usage log.
    if EXPOSURE.exists():
        return
    if PLAN.exists():
        raise FileNotFoundError(EXPOSURE)
    stores = [ROOT / 'data/used/usage.sqlite', ROOT / 'data/screened/news.sqlite']
    before = _hashes(stores)
    exposure = {k: sorted(v) for k, v in prior_exposure().items()}
    if before != _hashes(stores):
        raise ValueError('Exposure store changed during export')
    write_json(EXPOSURE, dict(exported_at=datetime.now(CHINA).isoformat(),
                              source_at_export=before, exposure=exposure))


def _plan():
    original, last = (read_json(p)['plan'] for p in (v6.PLAN, v8.PLAN))
    _check_hashes(original['inputs'])
    _check_hashes(last['inputs'])
    days = original['sessions']
    if (len(days) != 704 or days != last['sessions'] or (days[0], days[-1]) != (FIRST, LAST)
            or original['snapshots'] != last['snapshots'] or last['snapshots'] != list(SNAPSHOTS)
            or original['split_end_exclusive'] != last['split_end_exclusive']):
        raise ValueError('Unexpected reference calendar, issuer snapshots or splits')
    legacy, batches, pages = _archives()
    # Match cutoffs even if a previous request used a different page size.
    old = {parse_time(int(p.stem.split('_')[0])).isoformat() for p in pages}
    skipped = sorted(set(schedule(days)) & old)
    times = schedule(days, skipped)
    if len(skipped) != 340 or len(times) != 2476:
        raise ValueError('Unexpected historical anchor coverage')
    paths = [CONFIG, V3, v6.EDGES, v6.PLAN, v8.PLAN, v6.EXPOSURE, v8.EXPOSURE, EXPOSURE]
    paths.extend(p / n for p in batches for n in ('manifest.json', 'news.jsonl'))
    return dict(first=FIRST, last=LAST, page_size=PAGE_SIZE, sessions=days, anchors=list(ANCHORS),
                schedule=times, skipped=skipped, minimum_request_pause_seconds=MIN_PAUSE_SECONDS,
                snapshots=list(SNAPSHOTS), split_end_exclusive=original['split_end_exclusive'],
                publication_clock=['09:30:00', '14:50:00'], maximum_anchor_lag_minutes=90,
                inputs={**original['inputs'], **_hashes(paths + pages + legacy)})


def _registered():
    frozen = read_json(PLAN)['plan']
    if frozen != _plan():
        raise ValueError('Frozen V9 acquisition plan or inputs changed')
    return frozen


def register():
    if PLAN.exists():
        return _registered()
    if any(RAW.glob('*.json')) or MANIFEST.exists():
        raise ValueError('Refusing to register after V9 acquisition')
    _freeze_exposure()
    plan = _plan()
    write_json(PLAN, dict(frozen_at=datetime.now(CHINA).isoformat(), plan=plan))
    return plan


def collect():
    plan = _registered()
    base = read_json(CONFIG)
    # fetch_page already sleeps after each successful request and backs off on errors.
    config = dict(base, request_pause_seconds=max(MIN_PAUSE_SECONDS, base['request_pause_seconds']))
    fetched = 0
    for i, moment in enumerate(plan['schedule'], 1):
        if not _path(moment).exists():
            news.fetch_page(int(parse_time(moment).timestamp()), PAGE_SIZE, config, cache_dir=RAW)
            fetched += 1
        _read_page(moment)
        if i % 50 == 0 or i == len(plan['schedule']):
            print('CLS pages', i, '/', len(plan['schedule']), 'downloaded', fetched, flush=True)
    return plan


def _universe():
    """Read only the local, hash-checked issuer snapshots from the reference plan."""
    universe = []
    for day in SNAPSHOTS:
        data = read_json(ROOT / 'data/raw/market/universe' / (day + '.json'))['rows']
        known = (parse_time(day) + timedelta(days=1)).isoformat()
        issuers = [dict(code=r['code'], name=r['code_name'], known_from=known)
                   for r in data if r['code'].startswith(PREFIX)]
        if (len(issuers) < 5000 or len({i['code'] for i in issuers}) != len(issuers)
                or not all(i['name'] for i in issuers)):
            raise ValueError('Incomplete issuer snapshot ' + day)
        universe.extend(issuers)
    return universe


def _archive(base):
    """Exact exclusions span every prior page. Only timely observations enter history."""
    ids, hashes, titles, history = set(), set(), set(), {}
    for source in (v6.EXPOSURE, v8.EXPOSURE, EXPOSURE):
        prior = read_json(source)['exposure']
        ids.update(map(str, prior['used_ids']), map(str, prior['screened_ids']))
        hashes.update(prior['used_hashes'], prior['screened_hashes'])

    def exclude(row):
        ids.add(str(row['id']))
        hashes.add(row['content_hash'])
        if row['title']:
            titles.add(row['title'])

    legacy, batches, pages = _archives()
    for folder in batches:
        for row in load_news(folder):
            exclude(row)
    for path in legacy:
        for row in read_json(path)['news']:
            exclude(row)
    for path in pages:
        anchor = parse_time(int(path.stem.split('_')[0]))
        timing = v8._timing if path.parent.name == 'v8_bulletins' else v6._timing
        for item in read_json(path)['response']['data']['roll_data']:
            row = news.normalize(item, base)
            exclude(row)
            if row['id'] not in history and row['content'] and timing(item, anchor, base) is None:
                history[row['id']] = (anchor, row)
    return ids, hashes, titles, sorted(history.values(), key=lambda pair: (pair[0], pair[1]['id']))


def _build_rows(pages, universe, base, archive):
    prior_ids, prior_hashes, prior_titles, history = archive
    index, observed = SnapshotIndex(universe), v8._Observed()
    ids, hashes, titles = {}, {}, {}
    events, audit, sources = [], [], []
    cursor = 0

    def advance(before):
        nonlocal cursor
        while cursor < len(history) and history[cursor][0] < before:
            seen, row = history[cursor]
            observed.observe(dict(row, issuer_matches=index.matches(row), published_at=seen.isoformat()))
            cursor += 1

    previous = None
    for anchor, page in pages:
        # Consecutive V9 cutoffs are at least 90 minutes and one second apart.
        # Thus every valid item on the next page follows this entire page.
        if previous and anchor <= previous + v8.LAG:
            raise ValueError('Unordered or overlapping V9 page windows')
        previous = anchor
        local, pending = _Recent(), []
        rows = sorted(enumerate(page), key=lambda pair: (parse_time(pair[1]['ctime']), str(pair[1]['id'])))
        for i, item in rows:
            at, uid = parse_time(item['ctime']), str(item['id'])
            source = dict(id=uid, anchor=anchor.isoformat(), page=_path(anchor).name, index=i)
            reason, group = v8._timing(item, anchor, base), None
            if not FIRST <= at.date().isoformat() <= LAST:
                reason = 'out_of_bounds'
            if reason is None:
                row = news.normalize(item, base)
                h, title = row['content_hash'], row['title']
                if not row['content']:
                    reason = 'empty'
                elif uid in prior_ids:
                    reason = 'archive_id'
                elif h in prior_hashes:
                    reason = 'archive_content'
                elif title in prior_titles:
                    reason = 'archive_title'
                elif uid in ids:
                    reason, group = 'duplicate_id', ids[uid]
                elif h in hashes:
                    reason, group = 'duplicate_content', hashes[h]
                elif title in titles:
                    reason, group = 'duplicate_title', titles[title]
                else:
                    advance(at)
                    row['issuer_matches'] = index.matches(row)
                    group, similarity = observed.compare(row)
                    # Same-page text may suppress a retelling but never contributes to novelty.
                    within, _ = local.observe(row)
                    if group == uid and within != uid:
                        group = ids[within]
                    pending.append(row)
                    if group != uid:
                        reason = 'near_duplicate'
                if row['content']:
                    ids.setdefault(uid, group)
                    hashes.setdefault(h, group)
                    titles.setdefault(title, group)
                if reason is None:
                    row.update(event_group=uid, novelty_similarity=round(similarity, 8),
                               prior_status='unseen', split=_split(at),
                               whitelist_eligible=news.whitelisted(title + ' ' + row['content'], base))
                    events.append(row)
                    sources.append(source)
                    continue
            audit.append(dict(source, published_at=at.isoformat(), reason=reason, event_group=group))
        if pending:
            advance(anchor)
            for row in pending:
                observed.observe(dict(row, published_at=anchor.isoformat()))
    return events, audit, sources


def _check(events, audit, sources, screening, plan, base):
    # V8 validates every page position, time bound, split, screening ID and issuer date.
    v8._check(events, audit, sources, screening, plan, base)
    if len({r['title'] for r in events}) != len(events):
        raise ValueError('Duplicate V9 title')


def _verify_pages(events, audit, sources, plan, base):
    positions = {(s['anchor'], s['index']): (s, row) for s, row in zip(sources, events)}
    positions.update({(s['anchor'], s['index']): (s, None) for s in audit})
    raw_ids = set()
    for moment in plan['schedule']:
        anchor = parse_time(moment)
        for i, item in enumerate(_read_page(moment)):
            source, row = positions[moment, i]
            if str(item['id']) != source['id']:
                raise ValueError('V9 source ID mismatch')
            raw_ids.add(source['id'])
            if row is None:
                if parse_time(item['ctime']).isoformat() != source['published_at'] or not source['reason']:
                    raise ValueError('V9 exclusion provenance mismatch')
            elif (v8._timing(item, anchor, base) is not None
                  or any(row[k] != v for k, v in news.normalize(item, base).items())):
                raise ValueError('V9 retained text differs from the scheduled page')
    return len(raw_ids)


def _cached_inputs(plan):
    paths = [_path(t) for t in plan['schedule']]
    actual = set(RAW.glob('*.json'))
    missing = set(paths) - actual
    if missing:
        raise FileNotFoundError(f'Incomplete V9 cache, missing {len(missing)} scheduled pages')
    if actual != set(paths):
        raise ValueError('Unexpected unscheduled V9 pages')
    return {**plan['inputs'], **_hashes([PLAN] + paths)}


def _code():
    scripts = [ROOT / 'scripts' / f'v{i}_collect.py' for i in (5, 6, 8, 9)]
    modules = ('v4_news', 'v4_data', 'strategy_a_v2', 'news', 'common')
    return _hashes(scripts + [ROOT / 'src/ashare_event' / (m + '.py') for m in modules])


def _lines(name):
    with (BATCH / (name + '.jsonl')).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def _save(name, rows):
    path = BATCH / (name + '.jsonl')
    if path.exists():
        if _lines(name) != rows:
            raise ValueError('Existing V9 output differs: ' + name)
    else:
        temp = path.with_suffix('.' + str(time.time_ns()) + '.tmp')
        _write_lines(temp, rows)
        temp.rename(path)
    return sha(path)


def _summary(events, audit, sources, screening, plan, base):
    _check(events, audit, sources, screening, plan, base)
    ages = [(parse_time(s['anchor']) - parse_time(e['published_at'])).total_seconds()
            for s, e in zip(sources, events)]
    return dict(first=FIRST, last=LAST, sessions=len(plan['sessions']), schedule=plan['schedule'],
                pages=len(plan['schedule']), page_size=PAGE_SIZE, skipped=len(plan['skipped']),
                raw=len(events) + len(audit), raw_ids=_verify_pages(events, audit, sources, plan, base),
                earliest_lag_seconds=min(ages), latest_lag_seconds=max(ages),
                by_anchor_clock=dict(Counter(r['anchor'][11:19] for r in sources)),
                split_end_exclusive=plan['split_end_exclusive'], processing_minutes=base['processing_minutes'],
                maximum_anchor_lag_minutes=plan['maximum_anchor_lag_minutes'],
                **_counts(events, audit, screening))


def verify():
    manifest, plan = read_json(MANIFEST), _registered()
    if manifest['inputs'] != _cached_inputs(plan) or manifest['source_sha256'] != _code():
        raise ValueError('V9 input or source changed')
    events = load_news(BATCH)
    outputs = ('exclusions', 'provenance', 'screening')
    for name in outputs:
        if sha(BATCH / (name + '.jsonl')) != manifest[name + '_sha256']:
            raise ValueError('Altered V9 ' + name)
    audit, sources, screening = map(_lines, outputs)
    summary = _summary(events, audit, sources, screening, plan, read_json(CONFIG))
    if any(manifest[k] != v for k, v in summary.items()):
        raise ValueError('V9 manifest mismatch')
    return _counts(events, audit, screening)


def prepare():
    """Build from the registered files only. No fetch or market client is used here."""
    if MANIFEST.exists():
        return verify()
    plan = _registered()
    inputs, code = _cached_inputs(plan), _code()
    base, universe = read_json(CONFIG), _universe()
    print('Indexing earlier reports', flush=True)
    archive = _archive(base)
    print('Deduplicating', len(plan['schedule']), 'V9 pages', flush=True)
    pages = ((parse_time(t), _read_page(t)) for t in plan['schedule'])
    events, audit, sources = _build_rows(pages, universe, base, archive)
    if any(r['id'] in archive[0] or r['content_hash'] in archive[1] or r['title'] in archive[2]
           for r in events):
        raise ValueError('V9 prior exposure violation')
    prior = dict(zip(('archive_ids', 'archive_hashes', 'archive_titles', 'archive_history'), map(len, archive)))
    del archive
    print('Mapping', len(events), 'retained reports', flush=True)
    dependencies = {}
    screening = v6._screen(events, base, dependencies)
    if any(inputs[k] != v for k, v in dependencies.items()):
        raise ValueError('Screening inputs changed during preparation')
    summary = _summary(events, audit, sources, screening, plan, base)
    _check_hashes(inputs)
    _check_hashes(code)
    outputs = {name + '_sha256': _save(name, rows) for name, rows in [
        ('news', events), ('exclusions', audit), ('provenance', sources), ('screening', screening)]}
    write_json(MANIFEST, dict(
        status='complete', completed=datetime.now(CHINA).isoformat(), inputs=inputs, source_sha256=code,
        source='财联社历史电报，每个交易日按四个固定时点采样，跳过既有锚点。仅保留同日 09:30 至 14:50 '
               '发布、距页截止时间不超过 90 分钟且修订时间可核验的稿件，含部分午休。',
        caveat='与既有研究共用历史区间。每页最多 50 条，覆盖率未知，可能存在历史回填。'
               '页截止时间用作回放观测时点，无法证明发布时即已获得稿件。该批次不构成未来盲测。',
        revision_rule='Require published <= modified <= min(page cutoff, published + processing time)',
        issuer_snapshots=list(SNAPSHOTS), issuer_counts=dict(Counter(r['known_from'] for r in universe)),
        dedup_window_days=WINDOW.days,
        dedup='Exclude prior IDs, normalized titles and content hashes including discarded archive rows. '
              'Similarity uses only pages available strictly before publication. Same-page comparisons '
              'only suppress retellings. V8 history retains its 90-minute intraday rule.',
        command='python -m scripts.v9_collect --cached-only', **prior, **summary, **outputs))
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--collect-only', action='store_true')
    mode.add_argument('--cached-only', action='store_true')
    mode.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.register:
        registered = register()
        print('V9 sessions', len(registered['sessions']), 'skipped', len(registered['skipped']),
              'scheduled', len(registered['schedule']))
    elif args.collect_only:
        collect()
    else:
        print(verify() if args.verify else prepare())
