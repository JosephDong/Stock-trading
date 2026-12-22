"""Read immutable V4 development data without reopening its tests or rewriting its outputs."""
from collections import defaultdict
from datetime import timedelta
import json

from ashare_event.common import ROOT, parse_time, read_json, write_json
from ashare_event.cycle_market import covered_samples, load_calendar
from ashare_event.incremental_cycle import fingerprint
from ashare_event.v4_data import (RUN as OLD, EXTRA, POOL, V3, V4Client, calendar_for,
                                   limits, map_event, selection)
from ashare_event.v4_factors import v4_features
from ashare_event.v4_news import load_news

OUT = ROOT / 'runs/20261222-v5'
BLIND = ROOT / 'data/batches/v5_blind'
PLAN = read_json(ROOT / 'configs/research_v5.json')
PREVIOUS = ROOT / 'models/v4/model.json'
EDGES = ROOT / 'runs/20261210-215347/relations_snapshot.json'


def blind_mapping():
    base = read_json(ROOT / 'configs/default.json')
    feature_config, edges = read_json(V3)['feature_config'], read_json(EDGES)['edges']
    rows, audit = [], []
    lower, stop = map(parse_time, (PLAN['blind_start'], PLAN['blind_news_end_exclusive']))
    with (BLIND / 'provenance.jsonl').open(encoding='utf8') as f:
        anchors = {r['id']: parse_time(r['anchor']) for r in map(json.loads, f)}
    for row in load_news(BLIND):
        at = parse_time(row['published_at'])
        if (row['split'] != 'blind' or row['prior_status'] != 'unseen' or not lower <= at < stop
                or not at <= parse_time(row['modified_at']) <= anchors[row['id']]):
            raise ValueError('Blind identity, date or provenance mismatch')
        candidates = map_event(row, base, feature_config, edges)
        # Never simulate knowledge before the sampled page could have supplied the article.
        ready = at + timedelta(minutes=PLAN['delay'])
        admitted = bool(candidates) and anchors[row['id']] <= ready
        audit.append(dict(id=row['id'], mapped=bool(candidates), admitted=admitted,
                          codes=[c['code'] for c in candidates if c['eligible']]))
        if admitted:
            rows.append({**row, 'candidates': candidates, 'probability': 1.})
    return rows, audit


def enrich(rows, pool, end, past):
    history, events = defaultdict(list), {e['id']: e for e in rows}
    for article in load_news(pool):
        when = parse_time(article['published_at'])
        if when >= end:
            break
        for c in events.get(article['id'], {}).get('candidates', []):
            code = c['code']
            daily = past[code]
            prices = [daily[d] for d in sorted(daily) if
                      (when - timedelta(days=45)).date().isoformat() <= d < when.date().isoformat()]
            previous = [r for r in history[code] if parse_time(r['published_at']) < when]
            c['features'].update(v4_features(article, c, prices, previous))
            c['last_input_day'] = prices[-1]['date'] if prices else None
        for issuer in article['issuer_matches']:
            history[issuer['code']].append(article)


def division(split, folder=OUT):
    if split == 'blind':
        from scripts.v5_test import verify_access
        verify_access(folder)
        pool = BLIND
        rows, audit = blind_mapping()
        left, end = map(parse_time, (PLAN['blind_start'], PLAN['blind_end_exclusive']))
        original = read_json(folder / 'market_blind.json')
    else:
        pool = EXTRA if split == 'forward' else POOL
        rows, audit = selection(split, pool)
        left, end = limits(split)
        original = read_json(OLD / ('market_' + split + '.json'))
    if original['selection'] != audit or original['corpus'] != fingerprint(pool/'news.jsonl') or original['errors']:
        raise ValueError('Incomplete or altered market selection')
    base = read_json(ROOT / 'configs/default.json')
    client = V4Client(end, original['files'])
    try:
        calendar = (load_calendar(client, parse_time(PLAN['calendar_start']), parse_time(PLAN['calendar_end']))
                    if split == 'blind' else calendar_for(split, client, base))
        samples, coverage = covered_samples(rows, client, calendar, end,
                                            {**base, 'market_buffer_days': PLAN['buffer_days']})
    finally:
        client.close()
    enrich(rows, pool, end, client.past)
    write_json(folder/('coverage_' + split + '.json'), coverage)
    return rows, {(s['news']['id'], s['candidate']['code']): s for s in samples}, calendar, left, end
