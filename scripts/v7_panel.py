"""Replay one previously exposed V5 + V6 panel, without acquiring prices or writing archives.

Times are China-local, [left, right). Each source keeps its own signal and price
limits. V5 starts 2023-12-10, before V6 on 2024-01-01. The V5 holdout and
forward stop on 2025-12-26 and 2026-06-20, before V6 on 2026-01-01 and
2026-06-22. The shared account uses the union period. No bars are extrapolated.
The retired V5 blind and V6 repeat both belong to the exposed repeat cohort.
"""
from collections import defaultdict
from datetime import time, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ashare_event.common import ROOT, digest, parse_time, read_json
from ashare_event.cycle_market import covered_samples
from ashare_event.incremental_cycle import fingerprint
from ashare_event.v4_model import eligible_events, families
from scripts import v5_data as v5, v6_data as v6
from scripts.v5_update import NEXT as V5_NEXT
from scripts.v6_update import NEXT as V6_NEXT


def _verified(path, expected):
    if fingerprint(path) != expected:
        raise PermissionError('Changed archived input: ' + str(path))
    return read_json(path)


def _archive(split):
    """Verify the files with the frozen receipts. Only the requested split is replayed."""
    if split == 'repeat':
        old_file = v5.OUT / 'market_blind.json'
        old_market = _verified(old_file, read_json(v5.OUT / 'access.json')['market'])
        old = _verified(V5_NEXT / 'labels.json', read_json(V5_NEXT / 'receipt.json')['labels_sha256'])
        new = _verified(V6_NEXT / 'labels.json', read_json(V6_NEXT / 'receipt.json')['files']['labels.json'])
        proof = read_json(v6.OUT / 'repeat_summary.json')['files']
    else:
        freeze = read_json(v5.OUT / 'freeze.json')['state']['files']
        plan = _verified(v5.OUT / 'plan.json', freeze['plan'])
        old_file = v5.OLD / ('market_' + split + '.json')
        old_market = _verified(old_file, plan['inputs'][old_file.relative_to(ROOT).as_posix()])
        name = 'labels_' + split + '_0'
        old = _verified(v5.OUT / (name + '.json'), freeze[name])
        proof = read_json(v6.OUT / 'lock_repeat.json')['state']['proof']
        new = _verified(v6.OUT / split / 'labels.json', proof[split + '/labels.json'])
    market = _verified(v6.OUT / split / 'market.json', proof[split + '/market.json'])
    # V4Client requires a non-null file manifest to enforce offline access.
    for manifest in (old_market, market):
        if not isinstance(manifest['files'], dict) or not manifest['files']:
            raise PermissionError('Empty replay manifest')
    return old, new, market


def _v5_part(split):
    name = 'blind' if split == 'repeat' else split
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if name == 'blind':
            for file in v5.OUT.glob('*.json'):
                copyfile(file, folder / file.name)
        rows, prices, days, left, right = v5.division(name, folder)
        coverage = 'coverage_' + name + '.json'
        if fingerprint(folder / coverage) != fingerprint(v5.OUT / coverage):
            raise ValueError('V5 market coverage changed')
    # blind_mapping already applies the original news cutoff and anchor checks.
    if name != 'blind':
        cutoff = right - timedelta(days=v5.PLAN['reserve_days'])
        rows = [r for r in rows if parse_time(r['published_at']) < cutoff]
    return eligible_events(rows), prices, days, left, right


def _v6_part(split, market):
    """Equivalent to supplemental(), except coverage is checked in memory."""
    rows, audit = v6.mapping(split)
    left, right = v6.bounds(split)
    directory = v6.OUT / split
    state = read_json(directory / 'access.json')['state']
    if (market['state'] != state or state['dependencies'] != v6.dependency(split)
            or market['audit'] != audit or state['selection'] != digest(audit)):
        raise PermissionError('V6 market registration mismatch')
    client = v6.V4Client(right, market['files'])
    try:
        days = v6.calendar(split, client)
        samples, coverage = covered_samples(rows, client, days, right, {
            **v6.SETTINGS[1], 'market_buffer_days': v6.CFG['market_buffer_days']})
    finally:
        client.close()
    if coverage != read_json(directory / 'coverage.json'):
        raise ValueError('V6 market coverage changed')
    v6.enrich(rows, v6.BATCH, right, client.past)
    v6.add_factors(rows, v6.BATCH)
    prices = {(s['news']['id'], s['candidate']['code']): s for s in samples}
    return rows, prices, days, left, right


def _admitted(part, archive, split, origin, fields):
    """Match every admitted identity. Never use resolution, fill or return as a filter."""
    rows, prices, days, left, right = part
    reference = {(r['news_id'], r['code']): r for r in archive}
    if len(reference) != len(archive):
        raise ValueError('Duplicate archived pair')
    events, samples = [], {}
    for row in rows:
        pub = parse_time(row['published_at'])
        if not left <= pub < right:
            raise ValueError('Article outside its source period')
        event = {**row, 'origin': origin, 'split': split}
        events.append(event)
        for c in row['candidates']:
            key = row['id'], c['code']
            old = reference.pop(key, None)
            if (not old or not c['eligible'] or old['published_at'] != row['published_at']
                    or old['event_group'] != row['event_group'] or old['name'] != c['name']):
                raise ValueError('Unexpected or duplicate news-stock pair: ' + str(key))
            if (not fields.issubset(c['features']) or
                    ('features' in old and c['features'] != old['features']) or
                    (c.get('last_input_day') and c['last_input_day'] >= pub.date().isoformat())):
                raise ValueError('Missing, changed or future inputs: ' + str(key))
            if key in prices:
                sample = prices[key]
                if (sample['news']['id'], sample['candidate']['code']) != key:
                    raise ValueError('Miskeyed price sample')
                if parse_time(sample['coverage']['price_through']) >= right:
                    raise ValueError('Prices cross the source boundary')
                # An acquisition window can cover multiple articles. An exclusion
                # outside this article's own quotes must not affect an older fill.
                local=set(sample.get('unsupported_trade_days',())) & set(sample['daily'])
                samples[key] = {**sample, 'news': event, 'candidate': c, 'unsupported_trade_days':local}
    if reference:
        raise ValueError('Missing archived pairs: ' + str(len(reference)))
    return events, samples, days, left, right


def _check_prices(prices):
    """Reject input-order-dependent observations. Bound scratch space to one stock."""
    by_code = defaultdict(list)
    for (_, code), sample in prices.items():
        by_code[code].append(sample)
    for code, group in by_code.items():
        excluded = {}
        for sample in group:
            local = set(sample.get('unsupported_trade_days', ()))
            if not local.issubset(sample['daily']):
                raise ValueError('Exclusion outside observed dates for '+code)
            for day in sample['daily']:
                value = day in local
                if excluded.setdefault(day,value)!=value:
                    raise ValueError('Conflicting trade-day restrictions for '+code+' at '+day)
        if len(group) == 1:
            continue
        for field in ('bars', 'raw_bars', 'daily'):
            seen = {}
            for sample in group:
                items = (sample[field].items() if field == 'daily' else
                         ((b['start'], b) for b in sample[field]))
                for at, value in items:
                    if seen.setdefault(at, value) != value:
                        raise ValueError('Conflicting ' + field + ' for ' + code + ' at ' + str(at))


def panel(split):
    """Return (rows, prices, days, left, right) for one exposed partition."""
    if split not in v6.SPLITS:
        raise ValueError('Unknown partition: ' + str(split))
    old, new, market = _archive(split)
    fields = set(families(read_json(v5.V3)['features'])['news'])
    a = _admitted(_v5_part(split), old, split, 'v5', fields)
    b = _admitted(_v6_part(split, market), new, split, 'v6_extra', fields)
    rows = sorted(a[0] + b[0], key=lambda r: (parse_time(r['published_at']), r['id']))
    for field in ('id', 'event_group', 'content_hash'):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError('Duplicate event: ' + field)
    prices = {**a[1], **b[1]}
    _check_prices(prices)
    days = sorted(set(a[2]).union(b[2]))
    for sample in prices.values():
        sample['market_days'] = days
    return rows, prices, days, min(a[3], b[3]), max(a[4], b[4])


def segment(part, left, right, reserve_days=14):
    """Take a half-open fold using midnight bounds and retain pre-signal price history.

    Clip every market view at the fold end. Coverage diagnostics can mark an
    incomplete simulation, but neither missing feeds nor gaps remove signals.
    """
    rows, prices, calendar, start, stop = part
    if (not start <= left < right <= stop or reserve_days < 0 or
            any(t.time() != time.min for t in (left, right))):
        raise ValueError('Invalid fold bounds or reserve')
    cutoff = right - timedelta(days=reserve_days)
    subset = [r for r in rows if left <= parse_time(r['published_at']) < cutoff]
    days = [d for d in calendar if d < right.date()]
    last = (right.date() - timedelta(days=1)).isoformat()
    bounded = {}
    for row in subset:
        for c in row['candidates']:
            key = row['id'], c['code']
            if key not in prices:
                continue
            sample = prices[key]
            cov = sample['coverage']
            through = min(last, cov['price_through'])
            gaps = [d for d in cov['gap_days'] if d <= through]
            bars = [b for b in sample['bars'] if b['end'] < right]
            coverage = {**cov, 'gap_days': gaps, 'price_through': through, 'bars': len(bars),
                        'status': 'partial' if gaps else 'available'}
            bounded[key] = {**sample, 'coverage': coverage, 'bars': bars, 'market_days': days,
                            'raw_bars': [b for b in sample['raw_bars'] if b['end'] < right],
                            'daily': {d: v for d, v in sample['daily'].items() if d <= through},
                            'unsupported_trade_days': {d for d in sample['unsupported_trade_days'] if d <= through}}
    return subset, bounded, days, left, right
