"""Build the fixed V5 news holdout from CLS and BaoStock metadata only."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from ashare_event import market, news
from ashare_event.common import CHINA, ROOT, log_event, parse_time, read_json, write_json
from ashare_event.v4_collect import schedule
from ashare_event.v4_news import WINDOW, _write_lines, load_news, prepare_rows, sha


RAW = ROOT / 'data/raw/v5_bulletins'
BATCH = ROOT / 'data/batches/v5_blind'
PLAN = BATCH / 'schedule.json'
CONFIG = ROOT / 'configs/default.json'
V4 = ROOT / 'configs/research_v4.json'
CYCLE = ROOT / 'configs/incremental_cycle.json'
HISTORY = [ROOT / 'data/batches' / name for name in ('v4_pool', 'v4_forward')]
FIRST, LAST = '2026-06-22', '2026-11-30'
CAL_START, CAL_END = '2026-06-01', '2026-12-18'
SNAPSHOTS = ('2026-06-18', '2026-09-30')
PREFIX = ('sh.600', 'sh.601', 'sh.603', 'sh.605', 'sh.688', 'sz.000',
          'sz.001', 'sz.002', 'sz.003', 'sz.300', 'sz.301')


def _failure(_, **details):
    # Keep both clients' retry logs in this batch, outside legacy failure logs.
    log_event(RAW / 'failures.jsonl', **details)


def _sessions(calendar):
    first, last = parse_time(CAL_START), parse_time(CAL_END)
    expected = [(first + timedelta(days=i)).date().isoformat()
                for i in range((last - first).days + 1)]
    if ([r['calendar_date'] for r in calendar] != expected
            or any(r['is_trading_day'] not in ('0', '1') for r in calendar)):
        raise ValueError('Incomplete BaoStock calendar')
    days = [r['calendar_date'] for r in calendar if r['is_trading_day'] == '1']
    sessions = [d for d in days if FIRST <= d <= LAST]
    if not sessions or sessions[0] != FIRST or sessions[-1] != LAST:
        raise ValueError('Missing holdout boundary sessions')
    return sessions, [max(d for d in days if d <= t) for t in SNAPSHOTS]


def _reference():
    client = market.MarketClient()
    universe = []
    try:
        calendar = client.cached('calendar', CAL_START + '_' + CAL_END, 'query_trade_dates',
                                 start_date=CAL_START, end_date=CAL_END)
        days, snapshots = _sessions(calendar)
        for day in snapshots:
            rows = client.cached('universe', day, 'query_all_stock', day=day)
            effective = (parse_time(day) + timedelta(days=1)).isoformat()
            issuers = [dict(code=r['code'], name=r['code_name'], known_from=effective)
                       for r in rows if r['code'].startswith(PREFIX)]
            if (len(issuers) < 5000 or len({i['code'] for i in issuers}) != len(issuers)
                    or not all(i['name'] for i in issuers)):
                raise ValueError('Incomplete BaoStock snapshot ' + day)
            universe.extend(issuers)
    finally:
        client.close()
    return days, snapshots, universe, sorted(client.used_files)


def _hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def _freeze(days, snapshots, sources):
    cfg = read_json(V4)
    times = sorted(list(schedule(days, cfg)) + [parse_time(d + 'T' + cfg['extra_intraday']) for d in days])
    if cfg['page_size'] != 50 or len(set(times)) != 2 * len(days):
        raise ValueError('Expected two distinct 50-item requests per session')
    plan = dict(split='blind', first=FIRST, last=LAST, page_size=cfg['page_size'],
                sessions=days, anchors=cfg['anchors'], seed=cfg['seed'], intraday=cfg['extra_intraday'],
                snapshots=snapshots, schedule=[t.isoformat() for t in times],
                inputs=_hashes(sources + [CONFIG, V4, CYCLE]))
    if PLAN.exists():
        if read_json(PLAN)['plan'] != plan:
            raise ValueError('Refusing to change frozen V5 acquisition plan')
    else:
        write_json(PLAN, dict(frozen_at=datetime.now(CHINA).isoformat(), plan=plan))
    return plan


def _page_path(moment):
    return RAW / ('%d_50.json' % int(parse_time(moment).timestamp()))


def collect():
    with patch.object(market, 'log_event', _failure):
        days, snapshots, universe, sources = _reference()
    plan = _freeze(days, snapshots, sources)
    base = read_json(CONFIG)
    with patch.object(news, 'log_event', _failure):
        for i, moment in enumerate(plan['schedule'], 1):
            news.fetch_page(int(parse_time(moment).timestamp()), plan['page_size'], base, cache_dir=RAW)
            if i % 20 == 0:
                print('CLS pages', i, '/', len(plan['schedule']), flush=True)
    return plan, universe


def _page(payload, moment, size):
    """A stale or redirected page must not silently substitute for a scheduled page."""
    url = urlsplit(payload['url'])
    params = parse_qs(url.query)
    response = payload['response']
    items = response['data']['roll_data']
    if (url.scheme != 'https' or url.netloc != 'www.cls.cn' or url.path != '/v1/roll/get_roll_list'
            or params.get('last_time') != [str(int(moment.timestamp()))]
            or params.get('rn') != [str(size)] or response['errno'] != 0 or len(items) != size
            or not all(r.get('id') and r.get('ctime') for r in items)
            or max(parse_time(r['ctime']) for r in items) > moment):
        raise ValueError('Incorrect CLS page for ' + moment.isoformat())
    # No retrospective stock_list, tags, engagement, prominence or provider rankings.
    fields = ('id', 'ctime', 'modified_time', 'title', 'content', 'brief', 'shareurl')
    return [{k: r[k] for k in fields if k in r} for r in items]


def _build_rows(pages, universe, history, config, cycle):
    start, end = parse_time(config['start']), parse_time(config['end'])
    if history and parse_time(history[-1]['published_at']) >= start:
        raise ValueError('Historical exposure overlaps the blind window')
    items, audit = [], []
    for anchor, page in pages:
        for item in page:
            at = parse_time(item['ctime'])
            # V4 rejects unknown, retrograde and late revisions. Additionally, a
            # valid five-minute edit must already exist at this sampling cutoff.
            if (start <= at <= end and item.get('modified_time')
                    and anchor < parse_time(item['modified_time']) <= at + timedelta(minutes=config['processing_minutes'])):
                audit.append(dict(id=str(item['id']), published_at=at.isoformat(),
                                  reason='revision_after_anchor', event_group=None, anchor=anchor.isoformat()))
            else:
                items.append(item)
    # Full history supplies exact IDs and text hashes. V4 evicts similarity
    # postings older than WINDOW as it advances through the stream.
    events = prepare_rows(items, universe, config, cycle, history=history, audit=audit)
    for event in events:
        event['split'] = 'blind'
    audit.sort(key=lambda row: (row['published_at'], row['id']))
    return events, audit


def _provenance(events, pages):
    # Preserve the first eligible source page separately from all model features.
    sources = {}
    for anchor, items in sorted(pages, key=lambda pair: pair[0]):
        for index, item in enumerate(items):
            if item.get('modified_time') and parse_time(item['modified_time']) <= anchor:
                key = (str(item['id']), parse_time(item['ctime']).isoformat(),
                       parse_time(item['modified_time']).isoformat())
                sources.setdefault(key, dict(id=key[0], anchor=anchor.isoformat(),
                                              page=_page_path(anchor.isoformat()).name, index=index))
    return [sources[(r['id'], r['published_at'], r['modified_at'])] for r in events]


def _check_files(checksums):
    for key, expected in checksums.items():
        if sha(ROOT / key) != expected:
            raise ValueError('V5 input or output changed: ' + key)


def verify():
    manifest = read_json(BATCH / 'manifest.json')
    _check_files(manifest['inputs'])
    _check_files(manifest['source_sha256'])
    rows = load_news(BATCH)
    exclusions = BATCH / 'exclusions.jsonl'
    with exclusions.open(encoding='utf-8') as fp:
        reasons = Counter(json.loads(line)['reason'] for line in fp)
    provenance = BATCH / 'provenance.jsonl'
    with provenance.open(encoding='utf-8') as fp:
        sources = [json.loads(line) for line in fp]
    if sha(provenance) != manifest['provenance_sha256'] or len(rows) != len(sources):
        raise ValueError('V5 provenance mismatch')
    lag = timedelta(minutes=manifest['processing_minutes'])
    for row, source in zip(rows, sources):
        at = parse_time(row['published_at'])
        if (source['id'] != row['id'] or not FIRST <= at.date().isoformat() <= LAST
                or not at <= parse_time(row['modified_at']) <= min(at + lag, parse_time(source['anchor']))
                or any(parse_time(i['known_from']) > at for i in row['issuer_matches'])):
            raise ValueError('V5 point-in-time check failed')
    if (sha(exclusions) != manifest['exclusions_sha256'] or dict(reasons) != manifest['reasons']
            or manifest['raw'] != len(rows) + sum(reasons.values())
            or manifest['retained'] != len(rows)
            or len({r['id'] for r in rows}) != len(rows)
            or len({r['content_hash'] for r in rows}) != len(rows)
            or any(r['split'] != 'blind' or not r['historical_text_safe'] for r in rows)):
        raise ValueError('V5 batch integrity check failed')
    return len(rows)


def prepare():
    if (BATCH / 'manifest.json').exists():
        return verify()
    started = time.monotonic()
    plan, universe = collect()
    inputs = dict(plan['inputs'])
    inputs.update(_hashes([PLAN] + [p / f for p in HISTORY for f in ('manifest.json', 'news.jsonl')]))
    _check_files(inputs)
    history = [r for p in HISTORY for r in load_news(p)]
    config = dict(read_json(CONFIG), start=FIRST + 'T00:00:00+08:00', end=LAST + 'T23:59:59+08:00')
    cfg = read_json(V4)
    if parse_time(cfg['extra_end_exclusive']) > parse_time(config['start']):
        raise ValueError('V4 outcome window overlaps the new sample')
    pages, preflight = [], []
    frozen = parse_time(read_json(PLAN)['frozen_at'])
    for moment in plan['schedule']:
        path = _page_path(moment)
        inputs.update(_hashes([path]))
        payload = read_json(path)
        if parse_time(payload['fetched_at']) < frozen:
            preflight.append(moment)
        pages.append((parse_time(moment), _page(payload, parse_time(moment), plan['page_size'])))
    events, audit = _build_rows(pages, universe, history, config, read_json(CYCLE))
    provenance = _provenance(events, pages)
    raw = sum(len(data) for _, data in pages)
    if not events or len(events) + len(audit) != raw or raw != len(plan['sessions']) * 100:
        raise ValueError('Incomplete V5 news batch')
    _check_files(inputs)
    code = [Path(__file__).resolve()] + [ROOT / 'src/ashare_event' / (module + '.py') for module in
                                      ('v4_news', 'v4_collect', 'news', 'market', 'cycle_selection', 'common')]
    # Publish only a complete batch. Interrupted builds can reuse the scheduled cache.
    for name, records in [('news', events), ('exclusions', audit), ('provenance', provenance)]:
        target = BATCH / (name + '.jsonl')
        if target.exists():
            with target.open(encoding='utf-8') as fp:
                if [json.loads(line) for line in fp] != records:
                    raise ValueError('Existing V5 output differs: ' + name)
        else:
            _write_lines(target, records)
    manifest = dict(
        status='complete', completed=datetime.now(CHINA).isoformat(), split='blind',
        start=config['start'], end=config['end'], sessions=len(plan['sessions']),
        processing_minutes=config['processing_minutes'], pages=len(pages), page_size=plan['page_size'],
        source='财联社历史电报，每个交易日盘中及定时各一页。非全量，抽样概率未知。',
        schedule=plan['schedule'], preflight_pages=preflight,
        timing='Assumes a live news feed at publication. Sampling anchor is a retrospective cutoff only.',
        revision_rule='Require published <= modified <= min(page cutoff, published + processing time)',
        issuer_source='BaoStock query_all_stock, full replacement from next midnight, no tradeStatus filter',
        issuer_snapshots=plan['snapshots'], issuer_counts=dict(Counter(r['known_from'] for r in universe)),
        caveat='Archived responses retrieved retrospectively. Historical text and security names may be backfilled.',
        prior_news=len(history), dedup_window_days=WINDOW.days,
        raw=raw, raw_ids=len({str(r['id']) for _, page in pages for r in page}),
        retained=len(events), reasons=dict(Counter(r['reason'] for r in audit)),
        sampled_days=len({r['published_at'][:10] for r in events}),
        counts_by_month=dict(Counter(r['published_at'][:7] for r in events)),
        matches=sum(bool(r['issuer_matches']) for r in events),
        unmodified=sum(r['published_at'] == r['modified_at'] for r in events),
        news_sha256=sha(BATCH / 'news.jsonl'), exclusions_sha256=sha(BATCH / 'exclusions.jsonl'),
        provenance_sha256=sha(BATCH / 'provenance.jsonl'),
        inputs=inputs, source_sha256=_hashes(code), python=sys.version, seconds=time.monotonic() - started)
    write_json(BATCH / 'manifest.json', manifest)
    return verify()


if __name__ == '__main__':
    print('V5 blind rows', prepare())
